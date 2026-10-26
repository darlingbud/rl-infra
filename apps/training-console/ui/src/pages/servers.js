import {request} from '../api/client.js';
const PREFIX='/api/integrations/v1';
const statuses={queued:'排队',running:'运行中',recovering:'恢复核对',canceling:'取消中',succeeded:'已完成',failed:'执行失败',validation_failed:'校验未通过',canceled:'已取消'};
const scheduling={enabled:'启用',draining:'排空',disabled:'停用',retired:'退役'};
const health={online:'在线',offline:'离线',unknown:'未连接'};
const $=id=>document.getElementById(id);
const element=(tag,text,className)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node;};

export class ServersPage {
  constructor() {
    this.openJobId=null;this.logCursor=0;
    this.filter=null;this.cursor=null;this.timer=null;this.busy=false;this.generation=0;
    $('refresh-servers').onclick=()=>this.refresh();
    $('include-retired').onchange=()=>this.refresh();
    $('clear-server-filter').onclick=()=>{this.filter=null;void this.refresh();};
    $('load-more-jobs').onclick=()=>this.loadJobs(true);
    $('close-job-detail').onclick=()=>{$('job-detail').hidden=true;this.openJobId=null;history.replaceState(null,'','#servers');};
  }
  start() {this.stop();this.visible=true;void this.refresh();this.timer=setInterval(()=>this.refresh(),5000);}
  stop() {clearInterval(this.timer);this.timer=null;this.visible=false;}
  error(error){$('registry-error').textContent=error.message;$('registry-error').hidden=false;}
  async refresh() {
    if(this.busy)return;this.busy=true;$('registry-error').hidden=true;
    try {
      const {data}=await request(PREFIX+'/servers?include_retired='+$('include-retired').checked);
      $('executor-notice').textContent=data.executor_enabled?'执行器已接通。节点按并发上限和剩余显存自动领取任务，启动阶段错开；日志与产物统一回传网关。':'执行器尚未启用，任务仅排队。';
      $('gateway-name').textContent=data.gateway.display_name;$('gateway-url').textContent=data.gateway.url;
      $('node-total').textContent=data.registered_server_count;$('node-online').textContent=`${data.online_server_count} 台在线`;
      $('node-schedulable').textContent=data.schedulable_server_count;$('job-total').textContent=data.global_counts.total;
      $('job-queued').textContent=data.unassigned_counts.queued;
      $('server-rows').replaceChildren();$('servers-empty').hidden=data.servers.length>0;
      for(const server of data.servers) {
        const row=element('tr'),name=element('td'),button=element('button',server.display_name,'server-name');
        button.onclick=()=>{this.filter=server.server_id;void this.loadJobs(false);};
        name.append(button,element('small',server.server_id,'node-id'));row.append(name);
        const state=element('td',`${health[server.worker_status]} / ${scheduling[server.scheduling_status]} · 执行 ${server.active_execution_count??0}/${server.max_concurrent_jobs??1}`);
        const memory=server.capabilities.gpu_memory;
        if(memory?.total_mb!=null)state.append(element('small',`显存 ${((memory.used_mb??0)/1024).toFixed(1)} / ${(memory.total_mb/1024).toFixed(1)} GiB`,'node-id'));
        row.append(state);
        for(const value of [server.counts.total,server.counts.queued,server.counts.running,server.counts.succeeded,`${server.counts.failed} / ${server.counts.validation_failed}`])row.append(element('td',String(value)));
        const actions=element('td'),select=element('select');select.setAttribute('aria-label',`${server.display_name} 调度状态`);
        for(const [value,label] of Object.entries(scheduling)){const option=element('option',label);option.value=value;select.append(option);}
        select.value=server.scheduling_status;
        select.onchange=async()=>{select.disabled=true;try{await request(`${PREFIX}/servers/${server.server_id}/scheduling`,{method:'POST',body:{scheduling_status:select.value}});await this.refresh();}catch(error){this.error(error);select.value=server.scheduling_status;}finally{select.disabled=false;}};
        const capacity=element('select');capacity.setAttribute('aria-label',`${server.display_name} 最大并发任务数`);
        for(let count=1;count<=(server.capabilities.max_concurrent_jobs??1);count++){const option=element('option',`最多 ${count} 个任务`);option.value=String(count);capacity.append(option);}
        capacity.value=String(server.max_concurrent_jobs??1);
        capacity.onchange=async()=>{capacity.disabled=true;try{await request(`${PREFIX}/servers/${server.server_id}/concurrency`,{method:'POST',body:{max_concurrent_jobs:Number(capacity.value)}});await this.refresh();}catch(error){this.error(error);capacity.value=String(server.max_concurrent_jobs??1);}finally{capacity.disabled=false;}};
        actions.append(select,capacity);row.append(actions);$('server-rows').append(row);
      }
      await this.loadJobs(false);if(this.visible&&this.openJobId)await this.openJob(this.openJobId);
    }catch(error){this.error(error);}finally{this.busy=false;}
  }
  async loadJobs(append=false) {
    const generation=++this.generation;
    try {
      const query=new URLSearchParams({limit:'20'});if(this.filter)query.set('server_id',this.filter);if(append&&this.cursor)query.set('cursor',this.cursor);
      const {data}=await request(PREFIX+'/training-jobs?'+query);
      if(generation!==this.generation)return;
      if(!append)$('job-rows').replaceChildren();
      for(const job of data.items){const row=element('tr'),action=element('td'),link=element('button',`${job.action_id} / ${job.trajectory_revision}`,'server-name');link.onclick=()=>this.openJob(job.job_id);action.append(link);row.append(action,element('td',job.job_id),element('td',job.training_server_id||'未分配'),element('td',`${statuses[job.status]||job.status} / ${job.stage}`),element('td',new Date(job.created_at).toLocaleString('zh-CN')));$('job-rows').append(row);}
      this.cursor=data.next_cursor;$('load-more-jobs').hidden=!this.cursor;
      $('jobs-empty').hidden=$('job-rows').children.length>0;$('jobs-filter').textContent=this.filter?'节点 '+this.filter:'全部服务器';
    }catch(error){this.error(error);}
  }
  async openJob(jobId) {
    try {
      if(this.openJobId!==jobId){this.openJobId=jobId;this.logCursor=0;this.artifactSignature=null;$('job-logs').textContent='';}
      const {data}=await request(PREFIX+'/training-jobs/'+encodeURIComponent(jobId));
      $('job-detail').hidden=false;$('job-detail-title').textContent=data.action_id+' · '+data.trajectory_revision;
      $('job-detail-state').textContent=`${statuses[data.status]||data.status} / ${data.stage} · JOB ${data.job_id}`;
      $('job-detail-reason').textContent=data.error?.message||`${data.queue_reason} · 已完成 ${data.progress.completed_iterations}/${data.progress.total_iterations} · 校验 ${data.validation_status} · 交付 ${data.delivery_status}`;$('job-detail-summary').replaceChildren();
      for(const [label,value] of [['训练服务器',data.training_server_id||'尚未分配'],['当前GPU显存',data.gpu_memory_used_mb==null?'暂无采样':`${(data.gpu_memory_used_mb/1024).toFixed(2)} GiB`],['机器人',data.summary.robot||'go2'],['并行环境',data.summary.num_envs??'—'],['目标迭代',data.summary.iterations??'—'],['配置摘要',data.config_hash||'—']])$('job-detail-summary').append(element('dt',label),element('dd',String(value)));
      $('job-detail-config').textContent=JSON.stringify(data.resolved_config,null,2);
      $('job-preview').hidden=!data.preview_available;
      $('job-preview').onclick=()=>window.dispatchEvent(new CustomEvent('open-training-preview',{detail:data}));
      $('job-cancel').disabled=['succeeded','failed','validation_failed','canceled'].includes(data.status);
      $('job-cancel').onclick=async()=>{try{await request(PREFIX+'/training-jobs/'+data.job_id+'/cancel',{method:'POST',idempotencyKey:'cancel-'+data.job_id+'-'+data.attempt_id,body:{expected_attempt_id:data.attempt_id}});await this.openJob(data.job_id);}catch(error){this.error(error);}};
      $('job-retry').hidden=!(data.status==='failed'&&['exporting','validating','packaging','uploading','done'].includes(data.stage));
      $('job-retry').onclick=async()=>{try{await request(PREFIX+'/training-jobs/'+data.job_id+'/retry',{method:'POST',idempotencyKey:'retry-'+data.job_id+'-'+data.revision,body:{expected_attempt_id:data.attempt_id,stage:data.stage==='done'?'uploading':data.stage}});await this.openJob(data.job_id);}catch(error){this.error(error);}};
      const artifactSignature=data.artifacts.map(a=>a.artifact_id).join(',');
      if(this.artifactSignature!==artifactSignature){this.artifactSignature=artifactSignature;$('job-artifacts').replaceChildren();
      for(const artifact of data.artifacts){const link=element('a',`${artifact.name} (${artifact.size_bytes} bytes)`);link.href=new URL(artifact.download_url,location.origin).pathname;link.download=artifact.name;const row=element('p');row.append(link);$('job-artifacts').append(row);if(artifact.name==='sim2sim.mp4'){const video=element('video');video.controls=true;video.preload='metadata';video.src=link.href;video.className='validation-video';$('job-artifacts').append(video);}}}
      const logs=await request(PREFIX+'/training-jobs/'+data.job_id+'/logs?cursor='+this.logCursor);
      for(const line of logs.data.items)$('job-logs').textContent+=`[${line.stage}] ${line.text}\n`;
      this.logCursor=logs.data.next_cursor;
      if($('job-logs').textContent.length>200000)$('job-logs').textContent=$('job-logs').textContent.slice(-150000);
      history.replaceState(null,'','#training-jobs/'+data.job_id);
    }catch(error){this.error(error);}
  }
}
